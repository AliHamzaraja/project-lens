import unittest
from unittest.mock import patch

import app
import benchmark
import pdf_evidence
from test_group_reliability import passage, reply


class AttributionTests(unittest.TestCase):
    def setUp(self):
        self.hits = [passage("Oak", "Oak closed for repairs."),
                     passage("Pine", "Pine closed for flooding.")]

    def audit(self, text):
        return benchmark.audit(dict(mode="generated", answer=text), self.hits,
                               ["flooding", "repairs"], {"Pine1", "Oak1"},
                               ["Oak1", "Pine1"], ["Pine1", "Oak1"])

    def test_statement_order_is_independent(self):
        self.assertTrue(self.audit("Pine had flooding [2]. Oak needed repairs [1].")["citation_check"])

    def test_swaps(self):
        row = self.audit("Oak had flooding [1]. Pine needed repairs [2].")
        self.assertEqual(row["attribution"], "fact_conflict")
        self.assertFalse(row["citation_check"])
        self.assertEqual(self.audit("Oak needed repairs [2]. Pine had flooding [1].")["attribution"],
                         "citation_conflict")

    def test_uncertain(self):
        for text in ("Flooding and repairs [1,2].", "Oak ruled out repairs [1]. Pine had flooding [2]."):
            self.assertEqual(self.audit(text)["attribution"], "review")

    def test_extra_does_not_rescue_missing(self):
        def check(text):
            return benchmark.audit(dict(mode="generated", answer=text), self.hits, ["repairs"],
                                   {"Oak1"}, ["Oak1","Pine1"], ["Oak1"])
        row = check("Oak needed repairs [1][2].")
        self.assertTrue(row["supported_with_extra"])
        self.assertFalse(row["citation_check"])
        self.assertEqual(row["extra_pages"], ["Pine1"])
        self.assertFalse(check("Oak needed repairs [2].")["supported_with_extra"])
        self.assertEqual(check("Oak needed repairs [1][99].")["citation_status"], "invalid")

    def test_bad_citations_trigger_retry(self):
        answers = [reply("Oak had flooding [2]. Pine needed repairs [1]."),
                   reply("Oak needed repairs [1]. Pine had flooding [2].")]
        with patch.object(app, "ollama", side_effect=answers):
            result = app.generate("Why did both sites close?", self.hits, "test")
        self.assertEqual(result["retry_reason"], "document_conflict")
        self.assertEqual(result["mode"], "generated")

    def test_supplier_evidence(self):
        question = "Which firm provided the vans?"
        for text in ("The vans carried ten people.", "An unnamed supplier provided vans.",
                     "Aster supplied computers. The vans arrived later."):
            self.assertFalse(pdf_evidence.relevant_excerpt(question, text))
        for text in ("Aster provided the vans.", "The vans were supplied by Juniper Logistics."):
            self.assertTrue(pdf_evidence.relevant_excerpt(question, text))

    def test_recovery_rejects_topic_only(self):
        with patch.object(app, "ollama", return_value=reply('{"choices":[1]}')):
            result = pdf_evidence.recover("Which company supplied the vans?",
                                          [passage("Juniper", "Vans transported 71 students.")],
                                          "test", app.ollama, False)
        self.assertIsNone(result)
