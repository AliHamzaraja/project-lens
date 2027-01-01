import unittest
from unittest.mock import patch

import app
import benchmark_rerank
import pdf_rank


class EvidenceRankTests(unittest.TestCase):
    question = "What caused the warehouse closure?"
    lead = "Staff suspected flooding caused the warehouse closure. Tests ruled out flooding."
    fact = "Investigators traced the warehouse closure to an electrical fault."

    def test_single_preserves_hits(self):
        hits = [dict(text=self.lead), dict(text=self.fact)]
        result = pdf_rank.promote_causes(self.question, hits)
        self.assertIs(result[0], hits[1])
        self.assertNotIn("document_id", result[0])
        self.assertEqual(hits[0]["text"], self.lead)

    def test_negative_controls(self):
        for question in ["What caused the warehouse closure initially?",
                         "What caused the warehouse closure according to the rejected theory?",
                         "Who opened the warehouse?", "What caused the train delay?"]:
            with self.subTest(question=question):
                hits = [dict(text=self.lead), dict(text=self.fact)]
                self.assertEqual(pdf_rank.promote_causes(question, hits), hits)

    def test_unreliable_or_unrelated(self):
        for body in ["Flooding might have caused the warehouse closure.",
                     "Flooding caused the warehouse closure. This was later ruled out.",
                     "A fire caused the factory closure.", "The warehouse closure remains unknown."]:
            with self.subTest(body=body):
                hits = [dict(text=self.lead), dict(text=body)]
                self.assertEqual(pdf_rank.promote_causes(self.question, hits), hits)

    def test_conflicts_and_table_focus(self):
        hits = [dict(text=self.lead), dict(text=self.fact), dict(text="A fire caused the warehouse closure.")]
        self.assertEqual(pdf_rank.promote_causes(self.question, hits), hits)
        hits.pop()
        hits[0]["focus"] = {"kind": "cell"}
        self.assertEqual(pdf_rank.promote_causes(self.question, hits), hits)

    def test_require_every_responding_file(self):
        hits = [dict(text=self.lead, document_id="A"), dict(text=self.lead, document_id="B"),
                dict(text=self.fact, document_id="A")]
        self.assertEqual(pdf_rank.promote_causes(self.question, hits), hits)
        hits.append(dict(text="Strong winds caused the warehouse closure.", document_id="B"))
        self.assertEqual(pdf_rank.promote_causes(self.question, hits), hits[2:] + hits[:2])

    @patch.object(pdf_rank, "encoder")
    def test_neural_order_only_changes_in_evidence_mode(self, encoder):
        encoder.return_value.predict.return_value = [9., 2.]
        hits = [dict(text=self.lead), dict(text=self.fact)]
        for mode in ("cross", "evidence"):
            with patch.object(pdf_rank, "MODE", mode):
                out = pdf_rank.order(self.question, [hits])
                self.assertEqual(out, hits if mode == "cross" else hits[::-1])

    @patch.object(app, "DENSE", None)
    @patch.object(pdf_rank, "encoder")
    def test_benchmark(self, encoder):
        encoder.return_value.predict.side_effect = lambda pairs, **kw: [0.] * len(pairs)
        modes = ("coverage", "cross3", "evidence")
        report = benchmark_rerank.run("hard", 1, modes)
        self.assertEqual(tuple(report["summary"]), modes)
        self.assertIn("cross3_to_evidence", report["changes"])
        self.assertEqual(len(report["runs"]["evidence"][0]["rows"]), 40)
