import unittest
from unittest.mock import patch

import app
from pdf_evidence import reason_excerpt
from test_group_reliability import passage, reply


class ReasonRecovery(unittest.TestCase):
    def setUp(self):
        self.q = "Why was Maple restored according to the North report?"
        self.event = "The trustees restored Maple after a vote."
        self.reason = "They explained that the repairs had passed every inspection."
        self.hits = [passage("North", "Maple was restored in September."),
                     passage("South", "An unrelated decision."),
                     dict(passage("North", self.event+" "+self.reason), page=4)]
        self.answers = ["Maple was restored because the repairs had passed every inspection "+ref
                        for ref in ("[1].", "[2].")]

    def recover(self):
        return reason_excerpt(self.q, self.hits, "1", self.answers)

    def test_retry_preserves_original_passage_id(self):
        with patch.object(app, "ollama", side_effect=list(map(reply, self.answers))):
            row = app.run_model(self.q, self.hits, "llama3.2:3b")
        self.assertEqual(row["mode"], "extractive")
        self.assertEqual(row["answer"], f'“{self.hits[2]["text"]}” [3]')
        self.assertEqual(row["citation"], "Recovered excerpt · Auto-cited")

    def test_direct_reason(self):
        self.hits[2]["text"] = "Maple was restored because the repairs had passed every inspection."
        self.assertIsNotNone(self.recover())

    def test_wrong_file(self):
        self.hits[2]["document_id"] = "South"
        self.assertIsNone(self.recover())

    def test_ambiguous_pages(self):
        self.hits.append(dict(self.hits[2], page=5))
        self.assertIsNone(self.recover())

    def test_unrelated_event_or_disputed_reason(self):
        for text in ("The trustees restored Birch. "+self.reason,
                     self.event+" They denied that the repairs had passed every inspection.",
                     self.event+" Another group said the repairs had passed every inspection.",
                     "Maple was not restored because the repairs had passed every inspection."):
            self.hits[2]["text"] = text
            self.assertIsNone(self.recover())

    def test_disagreement(self):
        self.answers[1] = "Maple was restored because the city asked for it [2]."
        self.assertIsNone(self.recover())

    def test_surname_only_followup(self):
        self.q = self.q.replace("Maple", "Sam Maple")
        self.hits[0]["text"] = "Sam Maple was restored in September."
        self.assertIsNotNone(self.recover())
        self.hits[2]["text"] += " Pat Maple was restored too."
        self.assertIsNone(self.recover())
