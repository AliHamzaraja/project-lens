import unittest
from unittest.mock import patch

import app
import benchmark
import pdf_evidence
from test_group_reliability import passage, reply


class CountStages(unittest.TestCase):
    def setUp(self):
        self.hits = [passage("Oak", "The draft total was 1,250 visits in March."),
                     passage("Pine", "The auditor certified 1250 visits in March."),
                     passage("Oak", "The final total was 1190 visits in March.")]
        self.q = "Which site certified 1,250 visits in March?"

    def test_retry_keeps_ids_and_full_sources(self):
        with patch.object(app, "ollama", side_effect=[
                reply("Oak certified 1,250 visits [1]."), reply("Pine [2].")]) as chat:
            result = app.generate(self.q, self.hits)
        self.assertEqual(result["retry_reason"], "count_stage_mismatch")
        self.assertEqual(result["mode"], "generated")
        self.assertEqual(result["sources"], self.hits)
        prompt = chat.call_args.kwargs["messages"][1]["content"]
        self.assertIn('[2] PDF "Pine.pdf"', prompt)
        self.assertNotIn("Oak", prompt)

    def test_original(self):
        q = "Which site listed 1250 as the original March total?"
        with patch.object(app, "ollama", return_value=reply("Oak reported 1250 originally [1].")) as chat:
            self.assertEqual(app.generate(q, self.hits)["mode"], "generated")
            chat.assert_called_once()

    def test_repeated_failures(self):
        for wrong in ["Oak [1].", "Pine reported a draft total of 1250 [2].",
                      "Pine [1][2].", "Pine [99].", "No citation"]:
            with patch.object(app, "ollama", return_value=reply(wrong)) as chat:
                self.assertEqual(app.generate(self.q, self.hits)["mode"], "abstained")
                self.assertEqual(chat.call_count, 2)

    def test_no_unique_confirmed_source(self):
        for text in ["The auditor never certified 1250 visits in March.",
                     "The auditor certified 1250 visits in April."]:
            with patch.object(app, "ollama") as chat:
                result = app.generate(self.q, [self.hits[0], passage("East", text)])
                self.assertEqual(result["reason"], "ambiguous_count")
                chat.assert_not_called()
        hits = self.hits + [passage("West", "The final March tally was 1250 visits.")]
        self.assertEqual(pdf_evidence.count_sources(self.q, hits), {})

    def test_ordinary_questions(self):
        for q in ["Which site had 1250 visits?", "Which site certified 12.50%?",
                  "Which site certified 1250 visits in 2025?", "Compare the final totals.",
                  "Which site certified 250 visits?", "Which site certified 1250 and 1190?"]:
            self.assertIsNone(pdf_evidence.count_sources(q, self.hits))
        self.assertIsNone(pdf_evidence.count_sources(self.q, self.hits[1:]))

    def test_ferry_regression(self):
        data = benchmark.load_suite("hard")
        hits = [passage(k, data["pages"][k][n-1]) for k,n in
                [("Harbor",4), ("River",4), ("River",3), ("Harbor",3)]]
        q19, q20 = [data["cases"][n-1][1] for n in (19,20)]
        with patch.object(app, "ollama", side_effect=[
                reply("River certified 872 boardings [3]."), reply("Harbor [1]."),
                reply("River [3].")]):
            self.assertEqual(app.generate(q19, hits)["answer"], "Harbor [1].")
            self.assertEqual(app.generate(q20, hits)["attempts"], 1)
