import unittest
from unittest.mock import patch
from types import SimpleNamespace

import app
import pdf_evidence
from test_group_reliability import passage, reply


class DelayAnswers(unittest.TestCase):
    def setUp(self):
        self.q = "Did the power outage delay deliveries at Harbor?"
        self.text = ("Harbor operations. A power outage delayed the inventory update by one day. "
                     "Deliveries continued using paper forms.")
        self.hits = [passage("other", "Unrelated records."), passage("site", self.text)]

    def test_retry_verdict(self):
        with patch.object(app, "ollama", side_effect=[
                reply("Yes, the outage delayed the inventory update [2]."),
                reply("No. Deliveries continued using paper forms [2].")]):
            row = app.run_model(self.q, self.hits, "test")
        self.assertEqual(row["retry_reason"], "delay_mismatch")
        self.assertTrue(row["answer"].startswith("No."))
        self.assertEqual(row["mode"], "generated")

    def test_catalog_equivalent(self):
        q = "Did the power outage delay the inventory update?"
        with patch.object(app, "ollama", return_value=reply("Yes, by one day [2].")):
            self.assertEqual(app.generate(q, self.hits)["attempts"], 1)

    def test_refuse_wrong_source(self):
        with patch.object(app, "ollama", return_value=reply("No [1].")):
            self.assertEqual(app.generate(self.q, self.hits)["mode"], "abstained")

    def test_ask_fallback(self):
        hits = [dict(text=self.text, page=1)]
        with patch.object(app, "ollama", return_value=reply("Yes [1].")):
            row = app.answer_with_model(SimpleNamespace(question=self.q, chat_model=None), hits)
        self.assertEqual(row["mode"], "extractive")
        self.assertIn("Deliveries continued", row["answer"])

    def test_comparison_separates_fallback(self):
        with patch.object(app, "search", return_value=self.hits), patch.object(
                app, "ollama", return_value=reply("Yes [2].")):
            data = app.compare(app.Comparison(question=self.q))
        self.assertIn("Deliveries continued", data["delay_excerpt"])
        self.assertTrue(all(r["mode"] == "abstained" for r in data["results"]))

    def test_no_inference_from_ambiguous_text(self):
        for text in ("Harbor deliveries continued.", self.text.replace("using", "after a delay using"),
                     "Harbor. Investigators could not establish whether the outage delayed deliveries."):
            self.assertIsNone(pdf_evidence.delay_evidence(self.q, [passage("site", text)]))
